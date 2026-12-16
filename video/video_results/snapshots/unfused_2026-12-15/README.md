# Snapshot: unfused results, 2026-12-15

A frozen copy of the results before the fused FPGA experiment
(`video_processing/fpga_fused/`), kept so fused and unfused can be compared
later even if the original scripts are rerun. Read-only on purpose.

Copied from `video_processing/<backend>/results/<op>/`, same layout:

| folder | what | run at |
|---|---|---|
| `fpga/gray/`   | FPGA gray, separate design (`fpga/gray/design.v`), 160x120, 65 frames | 2026-12-15 18:15 |
| `fpga/sobel/`  | FPGA Sobel, separate design (`fpga/sobel/design.v`), input = OpenCV gray, 160x120, 65 frames | 2026-12-15 18:47 |
| `opencv/gray/`, `opencv/sobel/` | OpenCV, 160x120 and 320x240 | see each `_timing.json` |
| `numpy/gray/`, `numpy/sobel/`   | NumPy, 160x120 and 320x240 (Sobel input = OpenCV gray) | see each `_timing.json` |

Headline numbers (160x120, median per frame):

| | gray | Sobel | gray + Sobel |
|---|---|---|---|
| FPGA compute (on chip) | 0.288 ms | 0.098 ms | 0.386 ms |
| FPGA end to end | 2,399 ms | 780 ms | 3,179 ms |
| OpenCV | 3.7 µs | 28 µs | ~32 µs |
| NumPy | 47 µs | 73 µs | ~120 µs |

The frame arrays (`.npy`) were removed from the published repo; the timings and preview PNGs remain.

Integrity: `shasum -a 256 -c MANIFEST.sha256` (run inside this folder) checks every remaining file.
