# Sobel edge detection on a cloud FPGA

Sobel edge detection on a 128 x 128 grayscale image, with the per-pixel work
done in FPGA hardware ([Amaranth](https://amaranth-lang.org/)). The laptop
sends the image to the board over the Manhattan Reasoning SDK, reads the edge
map back, and compares it with an OpenCV reference.

## Add your own image

The project is set up to read `sobel/images/dog.jpg`. Save your own photo
there under that name (any size or format OpenCV can read), or pass another
file with `--image path/to/photo.png`.

## Setup

From the repo root, with Python 3.12:

```sh
python -m venv .venv
.venv/bin/pip install manhattan-reasoning-gym amaranth==0.5.* opencv-python numpy pytest
```

## Run

```sh
.venv/bin/python sobel/manager.py              # local simulated board (no cloud needed)
.venv/bin/python sobel/manager.py --cloud      # real cloud board (run `mrg login` first)
.venv/bin/python -m pytest sobel/tests         # tests (~2 min)
```

## Files

| File | What it does |
|---|---|
| `manager.py` | Entry point: load, prep, FPGA step, reference, display |
| `image_ops.py` | Image loading, prep and display (OpenCV) |
| `fpga_client.py` | Register map, pixel packing, paging protocol |
| `sim_board.py` | The design running in the Amaranth simulator |
| `reference.py` | OpenCV Sobel golden model |
| `hardware/sobel_design.py` | The FPGA design: Wishbone slave + Sobel engine |
| `tests/` | Golden model and simulation tests |
| `CLAUDE.md` | Detailed design notes (register map, pixel format, engine) |
