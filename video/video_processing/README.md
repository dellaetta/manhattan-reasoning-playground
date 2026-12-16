# video_processing

One folder per backend. Each reads the frames from `video_prep/frames/`, times the work, and writes its output frames and timings to its own `results/` folder. A new run replaces the previous one.

> **Not included:** the output frame arrays (`results/**/*.npy`) were removed from this repo, along with the input video. The timings (`*_timing.json`, `summary.csv`) and one preview PNG per result remain. The `view_results.py` players need the `.npy` files, so they only work after regenerating the inputs (`video_prep/`) and rerunning the backends.

## Backends

| folder | what it does |
|---|---|
| `opencv/` | `gray.py` (`cv2.cvtColor`) and `sobel.py` (`cv2.Sobel`). The CPU baseline. |
| `numpy/` | The same two steps in plain vectorized NumPy, using integer math that the FPGA can copy exactly. Compares itself with OpenCV. |
| `fpga/` | Two separate FPGA designs: `gray/` and `sobel/`. Each has a Verilog `design.v` and a `run_*.py` host script that uploads frames, starts the design and reads back the result. |
| `fpga_fused/` | One FPGA design that does BGR → gray → Sobel in a single pipeline, 16 pixels per clock. Also `cpu_chain.py`, which times the same full task on OpenCV and NumPy. |

`bench_common.py` (in `opencv/` and `numpy/`) is the shared timing harness: one warm-up pass, then repeated timed passes, medians reported, and a check that every pass gives the same output. Each folder also has a `view_results.py` that prints its tables and plays its output.

## How timing works

- **CPU:** median time per frame over repeated passes, with the clip already in memory.
- **FPGA compute:** a cycle counter on the chip, so network time is not included.
- **FPGA end to end:** upload, compute, download and control, timed separately for every frame.

Sobel steps take OpenCV's gray as input on every backend, so they compare Sobel alone.

## Usage

From the `video_processing/` folder:

```
python opencv/gray.py && python opencv/sobel.py
python numpy/gray.py && python numpy/sobel.py

mrg synth fpga/gray/design.v --top fpga_gray        # optional: local resource check (Docker)
FPGA_MAX_FRAMES=3 mrg run fpga/gray/run_gray.py --cloud
mrg run fpga/sobel/run_sobel.py --cloud
mrg run fpga_fused/run_fused.py --cloud
```

`FPGA_MAX_FRAMES=N` limits a run to N frames. `--cloud` builds the bitstream on the cloud (a few minutes per design).
