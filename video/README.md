# Video Processing: FPGA vs CPU

This experiment compares how fast an FPGA and a CPU process the same short video, frame by frame.

- **CPU:** Python with OpenCV, plus a plain NumPy version.
- **FPGA:** a Lattice ECP5-85 board on the Manhattan Reasoning cloud. The designs are written in Verilog and driven from Python through the `mrg` SDK. The laptop talks to the board over the network.

## The tasks

1. **Grayscale:** BGR → gray (0.299 R + 0.587 G + 0.114 B, in fixed point).
2. **Sobel edge detection:** gray → min(|Gx| + |Gy|, 255), 3x3, mirrored border.
3. **Fused (FPGA only):** BGR → gray → Sobel in a single on-chip pipeline.

Every backend gets the same input: a 65-frame clip of a wading bird (`bird.mov`, not included) resized to 160x120. Outputs are checked pixel by pixel against each other.

## Folders

| folder | what it holds |
|---|---|
| `video_prep/` | Turns the source video into fixed-size frame arrays that every backend reads. |
| `video_processing/` | The OpenCV, NumPy and FPGA implementations, each with its own timing and results. |
| `video_results/` | Compares all backends: tables, a chart, a report and a side-by-side video player. |

## Headline results (160x120, median per frame)

| BGR → Sobel | time per frame |
|---|---|
| FPGA fused, compute on chip | 26.7 µs |
| OpenCV | 32.1 µs |
| NumPy | 119 µs |
| FPGA unfused (two designs), compute on chip | 387 µs |
| FPGA fused, end to end (network included) | 2,565 ms |

- The fused FPGA design beat OpenCV on compute alone (about 1.2x).
- End to end, the FPGA is far slower: uploading each frame over the network takes over 90% of its time.
- FPGA output is bit-exact with NumPy. OpenCV's gray rounds differently on about 0.01% of pixels (off by at most 1).

Full numbers are in `video_results/results/report_160x120.md`.

## Data not included

The source video (`bird.mov`) and all frame arrays (`.npy`) were removed from this repo. What remains:

- all code;
- the timing results (`*_timing.json`, `summary.csv`), the reports and the chart;
- one preview PNG per result.

To rerun anything, start with your own clip (see `video_prep/README.md`). Every result, including the FPGA runs, then has to be regenerated. New numbers will differ from the ones above.

## Running it

Run from this folder, in order:

1. Put a clip at `video_prep/videos/bird.mov`, then run `python video_prep/prep_video.py`
2. The scripts in `video_processing/` (see its README)
3. `python video_results/compare.py`

Requirements: `numpy`, `opencv-python`, and the Manhattan Reasoning SDK (`mrg`) with an account for the FPGA runs.
