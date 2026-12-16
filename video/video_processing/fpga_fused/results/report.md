# Fused FPGA (BGR -> gray -> Sobel in one pass) vs CPU

## Compute time per frame, BGR -> Sobel, 160x120 (median)

| backend | how | per frame | vs OpenCV chain |
|---|---|---|---|
| OpenCV chain (cvtColor + Sobel) | - | - | - |
| NumPy chain (gray + Sobel) | - | - | - |
| FPGA fused, on chip (16 px/clock) | 1 pipeline | 26.7 µs | - |
| FPGA staged, on chip (gray + Sobel designs) | 2 runs | 0.387 ms | - |
| OpenCV, gray + Sobel timed separately | (sum of earlier runs) | 32.1 µs | - |
| NumPy, gray + Sobel timed separately | (sum of earlier runs) | 0.119 ms | - |

## FPGA end to end per frame, network included, 160x120 (median)

| design | total | upload | download | control |
|---|---|---|---|---|
| FPGA fused | 2,565 ms | 2,404 ms | 49 ms | 107 ms |
| FPGA staged (gray run + Sobel run) | 3,179 ms | 2,835 ms | 72 ms | 211 ms |

## Where the fused FPGA's time goes (median per frame)

| part | time | share |
|---|---|---|
| upload | 2,404 ms | 93.724% |
| compute (on chip) | 26.7 µs | 0.001% |
| download | 49 ms | 1.907% |
| control | 107 ms | 4.181% |
| total | 2,565 ms | 100% |

## Correctness of the fused FPGA (every pixel, border included)

| compared with | frames | result |
|---|---|---|
| NumPy chain | 65 | identical (bit for bit) |
| OpenCV chain | 65 | max diff 4, 674 px (0.054%)  (expected: OpenCV's gray rounding) |

## Notes

- No CPU chain timings yet: `python fpga_fused/cpu_chain.py`.
- Unfused (staged) numbers from video_results/snapshots/unfused_2026-12-15.
- Fused run: 65 frames, 0 retries.
- CPU: medians of repeated passes over the clip in memory. FPGA compute: the board's own cycle counter, so no network in it. FPGA end to end: one pass, network included.
- The fused design runs gray and Sobel at the same time in one pipeline; OpenCV and NumPy run them one after another, as they are normally used.
