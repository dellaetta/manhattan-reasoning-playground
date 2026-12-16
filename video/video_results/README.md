# video_results

Brings every backend's results together and compares them. It only reads results; it never runs a backend.

> **Not included:** the input video and all frame arrays (`.npy`) were removed from this repo, including those in the snapshot. The report, CSV and chart below were generated before the removal and are kept as the record of the experiment. Rerunning `compare.py` (its correctness checks and the player) needs the frames regenerated first: see `video_prep/` and `video_processing/`.

## Files

| file | purpose |
|---|---|
| `compare.py` | Builds the comparison tables, checks correctness from the saved frames, and plays all outputs side by side. |
| `results/report_160x120.md` | The full comparison: each step, the whole task, the FPGA time breakdown, and correctness. |
| `results/comparison_160x120.csv` | The same numbers as a table. |
| `results/timing_chart_160x120.png` | Bar chart of time per frame (log scale). |
| `snapshots/unfused_2026-12-15/` | A read-only copy of the OpenCV, NumPy and unfused FPGA results (timings and preview PNGs), kept for the comparison with the fused design. `MANIFEST.sha256` verifies the remaining files. |

## Usage

From the `video/` folder:

```
python video_results/compare.py            # tables, files, then the player
python video_results/compare.py --stats    # tables and files only
python video_results/compare.py --mp4      # also save the player grid as a video
```

The player shows a grid with one row per backend (OpenCV, NumPy, FPGA unfused, FPGA fused) and columns original | gray | Sobel. Press `d` to show the difference from OpenCV instead, magnified 64x.
