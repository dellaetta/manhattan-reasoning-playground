# OpenCV vs NumPy vs FPGA (unfused and fused)

## Each step, 160x120, median per frame

| step | source | per frame | whole video (65) | vs OpenCV (8 threads) |
|---|---|---|---|---|
| BGR -> gray | OpenCV (8 threads) | 3.7 µs | 0.314 ms | 1x |
| BGR -> gray | OpenCV (1 thread) | 3.7 µs | 0.315 ms | 1x |
| BGR -> gray | NumPy | 46.6 µs | 3.658 ms | 13x slower |
| BGR -> gray | FPGA unfused (end to end) | 2,399 ms | 178.3 s | 654,184x slower |
| BGR -> gray | FPGA unfused (compute on chip) | 0.288 ms | 19 ms | 79x slower |
| gray -> Sobel | OpenCV (8 threads) | 28.4 µs | 1.933 ms | 1x |
| gray -> Sobel | OpenCV (1 thread) | 29.5 µs | 2.095 ms | 1.04x slower |
| gray -> Sobel | NumPy | 72.6 µs | 5.433 ms | 2.55x slower |
| gray -> Sobel | FPGA unfused (end to end) | 780 ms | 64.3 s | 27,456x slower |
| gray -> Sobel | FPGA unfused (compute on chip) | 98.5 µs | 6.401 ms | 3.47x slower |

## Whole task, BGR -> Sobel, 160x120, median per frame

| source | how | per frame | vs OpenCV (8 threads) |
|---|---|---|---|
| OpenCV (8 threads) | gray + Sobel, timed separately | 32.1 µs | 1x |
| OpenCV (1 thread) | gray + Sobel, timed separately | 33.2 µs | 1.04x slower |
| NumPy | gray + Sobel, timed separately | 0.119 ms | 3.71x slower |
| FPGA unfused | compute on chip, 2 designs | 0.387 ms | 12x slower |
| FPGA fused | compute on chip, 1 pipeline | 26.7 µs | 1.20x faster |
| FPGA unfused | end to end (network included) | 3,179 ms | 99,089x slower |
| FPGA fused | end to end (network included) | 2,565 ms | 79,954x slower |

## What fusing gained on the FPGA

|  | unfused | fused | fused is |
|---|---|---|---|
| compute on chip | 0.387 ms | 26.7 µs | 14.5x faster |
| end to end | 3,179 ms | 2,565 ms | 1.24x faster |

## Where the FPGA's time goes, median per frame

| part | unfused gray | unfused Sobel | fused |
|---|---|---|---|
| upload | 2,180 ms | 654 ms | 2,404 ms |
| compute | 0.288 ms | 98.5 µs | 26.7 µs |
| download | 42 ms | 30 ms | 49 ms |
| control | 118 ms | 93 ms | 107 ms |
| total | 2,399 ms | 780 ms | 2,565 ms |

## Correctness (every pixel of every frame, border included)

| task | pair | result |
|---|---|---|
| BGR -> gray | OpenCV (1 thread) vs OpenCV (8 threads) | identical (bit for bit) |
| BGR -> gray | NumPy vs OpenCV (8 threads) | max diff 1, 153 px (0.012%) |
| BGR -> gray | FPGA unfused vs OpenCV (8 threads) | max diff 1, 153 px (0.012%) |
| BGR -> gray | FPGA unfused vs NumPy | identical (bit for bit) |
| gray -> Sobel | OpenCV (1 thread) vs OpenCV (8 threads) | identical (bit for bit) |
| gray -> Sobel | NumPy vs OpenCV (8 threads) | identical (bit for bit) |
| gray -> Sobel | FPGA unfused vs OpenCV (8 threads) | identical (bit for bit) |
| gray -> Sobel | FPGA unfused vs NumPy (Sobel input: OpenCV gray for both) | identical (bit for bit) |
| BGR -> Sobel | FPGA fused vs NumPy chain (NumPy gray -> NumPy Sobel) | identical (bit for bit) |
| BGR -> Sobel | FPGA fused vs OpenCV (8 threads) chain (expected: gray rounding) | max diff 4, 674 px (0.054%) |

## Same input?

| task | sources | same input |
|---|---|---|
| BGR -> gray | OpenCV (8 threads), OpenCV (1 thread), NumPy, FPGA unfused | yes |
| gray -> Sobel | OpenCV (8 threads), OpenCV (1 thread), NumPy, FPGA unfused | yes |
| BGR -> Sobel | FPGA fused vs the gray step's input | yes |

## Notes

- Unfused results from video_results/snapshots/unfused_2026-12-15.
- Fused run: 65 frames, 0 retries, run at 2026-12-15T19:50:12.
- No cpu_chain.py timings (optional): python video_processing/fpga_fused/cpu_chain.py.
- CPU: medians of repeated passes over the clip in memory. FPGA compute: the board's cycle counter (no network). FPGA end to end: one pass, network included.
- Fused: gray and Sobel run at the same time in one pipeline on the FPGA; OpenCV and NumPy run them one after another, as normally used. Unfused FPGA = gray design + Sobel design.
- The fused FPGA uses NumPy's gray, so it matches the NumPy chain exactly; OpenCV's gray rounds differently on ~0.01% of pixels and Sobel spreads that to a few neighbours.
