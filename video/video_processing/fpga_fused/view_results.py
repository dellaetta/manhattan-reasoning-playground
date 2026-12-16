"""See the fused results: BGR -> Sobel on the FPGA (one pass) vs the CPU.

Tables:
  1. Compute time per frame for the whole task (BGR in, Sobel out):
       OpenCV chain, NumPy chain       measured by cpu_chain.py
       FPGA fused (on chip)            measured by run_fused.py (cycle counter)
       FPGA staged (on chip)           gray + Sobel compute of the earlier
                                       separate designs, from the frozen snapshot
                                       video_results/snapshots/unfused_2026-12-15/
                                       (falls back to video_processing/*/results/)
  2. End to end per frame (network included) for the FPGA, fused vs staged
  3. Where the fused FPGA's time goes
  4. Correctness, computed from the saved frames

It also writes the tables to ``results/report.md``.

Player, 160x120 frames shown 2x, a 2 x 3 grid:

    original      | FPGA fused                 | OpenCV chain
    NumPy chain   | FPGA - NumPy chain, x64    | FPGA - OpenCV chain, x64

All black in a difference panel = identical. The NumPy one should stay black;
the OpenCV one shows a few specks (OpenCV's gray rounds differently).

Usage (from video_processing/, with the venv active):

    python fpga_fused/view_results.py
    python fpga_fused/view_results.py --stats     # tables only
    python fpga_fused/view_results.py --mp4       # also save the grid as .mp4

In the window: Space pauses, Left/Right (or , and .) step while paused,
q or Esc quits.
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
sys.path.insert(0, str(HERE))
import chain  # noqa: E402

SIZE = "160x120"
DIFF_GAIN = 64
RESULTS = HERE / "results"


def _find_video_dir() -> Path:
    for parent in HERE.parents:
        if (parent / "video_prep" / "frames").is_dir():
            return parent
    sys.exit("error: can't find video_prep/frames in any parent folder of this script")


VIDEO_DIR = _find_video_dir()
PROC = VIDEO_DIR / "video_processing"
FRAMES = VIDEO_DIR / "video_prep" / "frames"
# Unfused results: the frozen snapshot if it exists, else the live result folders.
SNAPSHOT = VIDEO_DIR / "video_results" / "snapshots" / "unfused_2026-12-15"


def unfused(backend: str, op: str) -> Path:
    """Folder with the unfused results of one backend and operation."""
    if SNAPSHOT.is_dir():
        return SNAPSHOT / backend / op
    return PROC / backend / "results" / op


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
    return f"{ms:,.0f} ms"


def vs(ms: float | None, ref: float | None) -> str:
    if ms is None or not ref:
        return "-"
    r = ms / ref
    if abs(r - 1) < 0.005:
        return "1x (reference)"
    return f"{r:.2f}x slower" if r > 1 else f"{1 / r:.2f}x faster"


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def one(path: Path, **match) -> dict | None:
    for r in read_rows(path):
        if all(r.get(k) == v for k, v in match.items()):
            return r
    return None


def num(row: dict | None, key: str) -> float | None:
    return float(row[key]) if row and row.get(key) else None


# ── tables ────────────────────────────────────────────────────────────────────


def gather() -> dict:
    fused = one(RESULTS / "fpga" / "summary.csv", size=SIZE)
    cpu = {r["backend"]: r for r in read_rows(RESULTS / "cpu" / "summary.csv")}
    g = one(unfused("fpga", "gray") / "summary.csv", size=SIZE)
    s = one(unfused("fpga", "sobel") / "summary.csv", size=SIZE)
    staged = None
    if g and s:
        staged = {k: num(g, k) + num(s, k) for k in
                  ("compute_median_ms", "per_frame_median_ms", "upload_median_ms",
                   "download_median_ms", "control_median_ms")}
    cpu_staged = {}
    for b in ("opencv", "numpy"):
        a = one(unfused(b, "gray") / "summary.csv", size=SIZE)
        c = one(unfused(b, "sobel") / "summary.csv", size=SIZE)
        if a and c:
            cpu_staged[b] = num(a, "per_frame_median_ms") + num(c, "per_frame_median_ms")
    return {"fused": fused, "cpu": cpu, "staged": staged, "cpu_staged": cpu_staged}


def build_tables(d: dict, checks: list[list[str]]):
    tables = []
    cpu, fused, staged = d["cpu"], d["fused"], d["staged"]
    ref = num(cpu.get("opencv"), "per_frame_median_ms")

    rows = []
    for b, label in (("opencv", "OpenCV chain (cvtColor + Sobel)"), ("numpy", "NumPy chain (gray + Sobel)")):
        ms = num(cpu.get(b), "per_frame_median_ms")
        rows.append([label, f"{cpu[b]['threads']} thread(s)" if b in cpu else "-", fmt_ms(ms), vs(ms, ref)])
    ms = num(fused, "compute_median_ms")
    rows.append(["FPGA fused, on chip (16 px/clock)", "1 pipeline", fmt_ms(ms), vs(ms, ref)])
    ms = staged["compute_median_ms"] if staged else None
    rows.append(["FPGA staged, on chip (gray + Sobel designs)", "2 runs", fmt_ms(ms), vs(ms, ref)])
    for b, label in (("opencv", "OpenCV, gray + Sobel timed separately"),
                     ("numpy", "NumPy, gray + Sobel timed separately")):
        ms = d["cpu_staged"].get(b)
        rows.append([label, "(sum of earlier runs)", fmt_ms(ms), vs(ms, ref)])
    tables.append((f"Compute time per frame, BGR -> Sobel, {SIZE} (median)",
                   ["backend", "how", "per frame", "vs OpenCV chain"], rows))

    rows = []
    if fused:
        rows.append(["FPGA fused", fmt_ms(num(fused, "per_frame_median_ms")),
                     fmt_ms(num(fused, "upload_median_ms")), fmt_ms(num(fused, "download_median_ms")),
                     fmt_ms(num(fused, "control_median_ms"))])
    if staged:
        rows.append(["FPGA staged (gray run + Sobel run)", fmt_ms(staged["per_frame_median_ms"]),
                     fmt_ms(staged["upload_median_ms"]), fmt_ms(staged["download_median_ms"]),
                     fmt_ms(staged["control_median_ms"])])
    if rows:
        tables.append((f"FPGA end to end per frame, network included, {SIZE} (median)",
                       ["design", "total", "upload", "download", "control"], rows))

    if fused:
        total = num(fused, "per_frame_median_ms")
        rows = [[label, fmt_ms(num(fused, key)), f"{100 * num(fused, key) / total:.3f}%"]
                for label, key in (("upload", "upload_median_ms"), ("compute (on chip)", "compute_median_ms"),
                                   ("download", "download_median_ms"), ("control", "control_median_ms"))]
        rows.append(["total", fmt_ms(total), "100%"])
        tables.append(("Where the fused FPGA's time goes (median per frame)", ["part", "time", "share"], rows))

    if checks:
        tables.append(("Correctness of the fused FPGA (every pixel, border included)",
                       ["compared with", "frames", "result"], checks))
    return tables


def correctness() -> tuple[list[list[str]], dict | None]:
    path = RESULTS / "fpga" / f"bird_{SIZE}.npy"
    if not path.is_file():
        return [], None
    fpga = np.load(path)
    src = np.load(FRAMES / f"bird_{SIZE}.npy", mmap_mode="r")[: len(fpga)]
    refs = {name: np.stack([fn(np.asarray(f)) for f in src]) for name, fn in chain.CHAINS.items()}
    rows = []
    for name, label in (("numpy", "NumPy chain"), ("opencv", "OpenCV chain")):
        diff = np.abs(fpga.astype(np.int16) - refs[name].astype(np.int16))
        k = int(np.count_nonzero(diff))
        verdict = ("identical (bit for bit)" if k == 0 else
                   f"max diff {int(diff.max())}, {k:,} px ({100 * k / diff.size:.3f}%)"
                   + ("  (expected: OpenCV's gray rounding)" if name == "opencv" else ""))
        rows.append([label, str(len(fpga)), verdict])
    return rows, {"fpga": fpga, "src": src, **refs}


def print_table(title, header, rows) -> None:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    print(f"\n{title}")
    print("  " + "  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))


def write_md(tables, notes) -> Path:
    out = ["# Fused FPGA (BGR -> gray -> Sobel in one pass) vs CPU", ""]
    for title, header, rows in tables:
        out += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        out.append("")
    out += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "report.md"
    path.write_text("\n".join(out))
    return path


# ── player ────────────────────────────────────────────────────────────────────


def tile(img, label: str, scale: int) -> np.ndarray:
    img = np.array(img, copy=True)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if scale > 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for color, thick in (((0, 0, 0), 3), ((0, 255, 255), 1)):
        cv2.putText(img, label, (5, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, thick, cv2.LINE_AA)
    return img


def diff_img(a, b) -> np.ndarray:
    d = np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)) * DIFF_GAIN
    return np.clip(d, 0, 255).astype(np.uint8)


def compose(v: dict, i: int, scale: int) -> np.ndarray:
    grid = [[(v["src"][i], "original"), (v["fpga"][i], "FPGA fused"), (v["opencv"][i], "OpenCV chain")],
            [(v["numpy"][i], "NumPy chain"),
             (diff_img(v["fpga"][i], v["numpy"][i]), f"FPGA - NumPy, x{DIFF_GAIN}"),
             (diff_img(v["fpga"][i], v["opencv"][i]), f"FPGA - OpenCV, x{DIFF_GAIN}")]]
    rows = []
    for row in grid:
        tiles = []
        for img, label in row:
            t = tile(img, label, scale)
            tiles += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
        rows.append(np.hstack(tiles[:-1]))
    img = np.vstack([rows[0], np.full((4, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
    cv2.putText(img, f"{i + 1}/{len(v['fpga'])}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1, cv2.LINE_AA)
    return img


def fps() -> float:
    meta = FRAMES / "bird_meta.json"
    if meta.is_file():
        return float(json.loads(meta.read_text())["source"].get("fps") or 30.0)
    return 30.0


def play(v: dict, scale: int) -> None:
    n = len(v["fpga"])
    title = "Fused FPGA vs CPU chains"
    delay = max(1, int(1000 / fps()))
    paused, i = False, 0
    print(f"playing ({n} frames): Space pause, Left/Right step, q/Esc quit")
    while True:
        cv2.imshow(title, compose(v, i, scale))
        key = cv2.waitKeyEx(0 if paused else delay)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif paused and key in (ord("."), 63235, 65363, 2555904):
            i = (i + 1) % n
        elif paused and key in (ord(","), 63234, 65361, 2424832):
            i = (i - 1) % n
        if not paused:
            i = (i + 1) % n
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def write_mp4(v: dict, scale: int) -> None:
    out = RESULTS / f"bird_{SIZE}_fused.mp4"
    h, w = compose(v, 0, scale).shape[:2]
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps(), (w, h))
        if writer.isOpened():
            break
        writer.release()
    else:
        print("note: this OpenCV build can't write .mp4 files; skipped")
        return
    for i in range(len(v["fpga"])):
        writer.write(compose(v, i, scale))
    writer.release()
    print(f"wrote {rel(out)} ({w}x{h}, codec {codec})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Show the fused FPGA results next to the CPU.")
    ap.add_argument("--stats", action="store_true", help="tables only")
    ap.add_argument("--mp4", action="store_true", help="also save the grid as an .mp4")
    ap.add_argument("--scale", type=int, default=2, help="upscale per panel (default 2)")
    args = ap.parse_args()

    d = gather()
    checks, views = correctness()
    notes = []
    if d["fused"] is None:
        notes.append("No fused FPGA results yet: `mrg run fpga_fused/run_fused.py --cloud` (from video_processing/).")
    if not d["cpu"]:
        notes.append("No CPU chain timings yet: `python fpga_fused/cpu_chain.py`.")
    if d["staged"] is None:
        notes.append(f"No staged FPGA results in {rel(unfused('fpga', 'gray').parent)} (gray and sobel).")
    else:
        notes.append(f"Unfused (staged) numbers from {rel(unfused('fpga', 'gray').parent.parent)}.")
    if d["fused"]:
        notes.append(f"Fused run: {d['fused']['frames']} frames, {d['fused'].get('retries', '0')} retries.")
    notes.append("CPU: medians of repeated passes over the clip in memory. FPGA compute: the board's own "
                 "cycle counter, so no network in it. FPGA end to end: one pass, network included.")
    notes.append("The fused design runs gray and Sobel at the same time in one pipeline; "
                 "OpenCV and NumPy run them one after another, as they are normally used.")

    tables = build_tables(d, checks)
    for t in tables:
        print_table(*t)
    print()
    for n in notes:
        print(f"note: {n}")
    print(f"\nwrote {rel(write_md(tables, notes))}")

    if views is None:
        if not args.stats:
            print("nothing to play yet (no fused FPGA frames)")
        return
    if args.mp4:
        write_mp4(views, args.scale)
    if not args.stats:
        play(views, args.scale)


if __name__ == "__main__":
    main()
