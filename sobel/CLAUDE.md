# Sobel edge detection on the cloud FPGA

Goal: run Sobel edge detection on a 128 x 128 grayscale image, with the
per-pixel work done in FPGA hardware. The host (laptop) preps the image,
sends pixels over the Manhattan Reasoning SDK, reads the edge map back,
and compares it against an OpenCV reference.

Started as a copy of `examples/hello_wishbone`.

## Rules

- Only edit files inside `examples/sobel/`. Never modify
  `examples/hello_wishbone/` or the SDK in `src/`.
- Do not commit or push to GitHub unless explicitly asked.
- Never use the cloud board (`manager.py --cloud`, `mrg run`, or a
  `SobelFPGA()` without `app=`) unless the user explicitly asks for a board
  run. Test locally with `sim_board.SimBoard` first.
- Use the venv: `.venv/bin/python` (Python 3.12). OpenCV (`opencv-python`)
  is installed in the venv but is NOT a declared SDK dependency in
  `pyproject.toml`; don't add it there.
- `amaranth` (0.5) and `pytest` are installed in the venv for simulation.
- Build file paths from `Path(__file__)`, never from the current working
  directory, so scripts run from any folder.

## Layout

```
examples/sobel/
  CLAUDE.md
  manager.py             # directs the workflow; no OpenCV or SDK calls of its own
  image_ops.py           # all OpenCV prep + display
  fpga_client.py         # all FPGA talk: register map, packing, paging protocol
  sim_board.py           # local simulated board: the real design in the Amaranth sim, App-compatible
  reference.py           # OpenCV Sobel golden model (compare() still planned)
  sobel_sdk.py           # hello_wishbone echo smoke test (mrg run); retire later
  hardware/
    sobel_design.py      # Amaranth SobelSlave: stage 2, paged IN/OUT memories + Sobel engine
  images/
    dog.jpg              # test photo, 748 x 748 color
  tests/
    test_reference.py    # golden model vs hand-computed cases (5 tests)
    test_design.py       # Amaranth sim of sobel_design.py vs reference.py (26 tests, ~2 min)
```

## Module responsibilities

| Module | Owns | Must not |
|---|---|---|
| `manager.py` | CLI flags, order of steps, printing a summary | contain image math or bus traffic |
| `image_ops.py` | `load_image`, `prep_for_fpga` (gray -> center-crop -> 128x128 `INTER_AREA`), `show(dict of windows)` | know about the FPGA |
| `fpga_client.py` | `Regs`, `pack_pixels`/`unpack_pixels`, `SobelFPGA(app=None)` with `run(gray) -> edges` and `loopback(gray)` | import cv2 or display anything |
| `sim_board.py` | `SimBoard` (App-compatible: read/write/`with`), `Bus` (Wishbone handshake used by tests), `load_design()` | be imported by the hardware |
| `reference.py` | `sobel_reference(gray) -> edges` with the exact hardware rules, `compare(a, b)` stats/diff image | depend on fpga_client |
| `hardware/sobel_design.py` | the Wishbone slave + Sobel engine | import numpy/cv2/host code (it runs on the build server) |

Pipeline in `manager.py`: load -> prep -> FPGA step (Sobel by default, `--loopback`
for write + read back; simulated board by default, `--cloud` for the real
board, `--no-fpga` to skip) -> OpenCV reference Sobel -> show original / gray /
FPGA result / OpenCV Sobel. Compare + diff window planned (not wanted yet).

## Commands

```sh
.venv/bin/python examples/sobel/manager.py              # LOCAL: Sobel on the simulated board
.venv/bin/python examples/sobel/manager.py --loopback   # LOCAL: write + read back on the simulated board
.venv/bin/python examples/sobel/manager.py --no-fpga    # skip the FPGA step
.venv/bin/python examples/sobel/manager.py --cloud      # REAL cloud board (only when the user asks)
.venv/bin/python examples/sobel/manager.py --no-show    # no windows
.venv/bin/python -m pytest examples/sobel/tests -v      # all tests, local, ~2 min
mrg run examples/sobel/sobel_sdk.py                     # echo smoke test (from repo root)
```

The SDK builds and programs the board on the first `app.read`/`app.write`,
so `fpga_client` works under plain `python`; `mrg run` is only needed for
files with an `@app.local_entrypoint()`. The user is always logged in; don't check.
`sobel_sdk.py` uses a cwd-relative `design=` path, so run it from the repo
root. It is the old echo test and does NOT work against the current design
(it writes to 0x000, now CTRL).

## Hardware plan

### Bus constraints

- **Wishbone contract** (keep exactly as in hello_wishbone): ports
  `wb_cyc, wb_stb, wb_we, wb_adr[9] (word address), wb_dat_w[32],
  wb_sel[4], wb_dat_r[32], wb_ack`. Registered single-cycle ack guarded by
  `~wb_ack`. `sel` may be ignored (full-word access).
- **The bus window is only 2 KB = 512 words**, but the image is 16 KB.
  The window limits *addressing*, not on-chip memory: the design keeps the
  whole input and output images in its own block RAM (2 x 16 KB, ~16 of
  the ECP5-85's 208 DP16KD blocks) and exposes them through **pages**.

### Register map (byte addresses; mirrored in `fpga_client.Regs`)

| Addr | Name | Access | Meaning |
|---|---|---|---|
| 0x000 | CTRL | W | bit0 START (ignored while BUSY) |
| 0x004 | STATUS | R | bit0 BUSY, bit1 DONE (DONE clears on START) |
| 0x008 | PAGE | RW | page 0-31 mapped into the windows below |
| 0x00C | ID | R | `0x50BE0002` (stage 2; stage 1 was `0x50BE0001`), proves the right bitstream is loaded |
| 0x400-0x5FC | IN_WINDOW | RW | 128 words = rows 4*PAGE .. 4*PAGE+3 of the input image |
| 0x600-0x7FC | OUT_WINDOW | R | same rows of the edge image |

Host flow (`SobelFPGA.run`): for each page, write PAGE then burst-write
128 words to IN_WINDOW -> write START -> poll STATUS until DONE -> for each
page, write PAGE then burst-read 128 words from OUT_WINDOW.
In hardware, word address `adr` in a window maps to image word
`PAGE * 128 + (adr & 0x7F)`. Don't write IN_WINDOW while BUSY.

### Pixel format

- uint8, row-major, 4 pixels per 32-bit word.
- **First pixel in bits 7:0, fourth in bits 31:24**
  (`fpga_client.pack_pixels`/`unpack_pixels`). Hardware must match.

### Sobel rules (hardware and reference must match bit-for-bit)

- Kernels: `Gx = [-1 0 1; -2 0 2; -1 0 1]`, `Gy = [-1 -2 -1; 0 0 0; 1 2 1]`
  (same as `cv2.Sobel(..., ksize=3)`).
- Magnitude `min(|Gx| + |Gy|, 255)` -- no square root in hardware.
  Gx/Gy fit in 11-bit signed (+-1020); the sum needs 12 bits before clamping.
- **Border: the outer 1-pixel ring of the output is 0.** The reference
  must zero it too (OpenCV's default border mode differs, but interior
  pixels are then exact).

### Engine (implemented: "word approach")

- FSM `IDLE -> FETCH (10 clocks) -> COMPUTE -> WRITE`, once per output word
  (4 pixels): fetch the 3 x 3 block of input words around it (3 rows x 12
  pixels; words outside the image read as 0), run 4 Sobel units in
  parallel, apply the border mask, write one packed word.
- 12 clocks/word -> 49,152 clocks/image (~1 ms at 50 MHz).
- The input memory has a second read port just for the engine; the output
  memory has an engine write port and a bus read port.
- FETCH issues address k while capturing data for k-1 (block RAM read
  latency is 1 clock). COMPUTE registers the result to keep the arithmetic
  path short for timing.
- Optional later speed-up: line buffers + a shift-register window,
  1 word/clock. Only worth it as a learning exercise at this image size.

### Constants shared between host and hardware

`WIDTH`, `HEIGHT`, the register addresses, `SOBEL_ID` and the page size
are defined in both `fpga_client.py` and `hardware/sobel_design.py`
(the design runs on the build server and must not import host code).
`tests/test_design.py::test_constants_match_host_client` asserts they match.

## Testing approach

- `reference.py` is the source of truth; test it on tiny hand-computed
  images (a flat image gives all-zero edges; a vertical step gives a known Gx).
- Simulate `hardware/sobel_design.py` in the Amaranth simulator against
  `reference.py` before any cloud build. `tests/test_design.py` covers
  registers, paging, START/BUSY/DONE semantics, engine clock count, and 10
  image patterns (steps, single pixel, word seams, clamping, border frame,
  random) plus dog.jpg through the real `fpga_client` on `SimBoard`.
- Mutation-checked: removing the clamp, capturing fetch data a step late,
  dropping the left/right border mask, or shifting the window by a pixel
  each make tests fail.
- On the board (stage 2): `manager.py` compares the FPGA output with
  `reference.py` and must report 0 mismatched pixels.
- `examples/ffn_accel/` is the reference for a compute accelerator over
  the same 2 KB window (control FSM, `golden.py`, separate `accel.py`
  driver, local `synth.py` resource check); `mrg synth <design.py>` checks
  resource use locally without the cloud.

## Status

- [x] Image prep + display (`image_ops.py`, `manager.py`)
- [x] Pixel packing format (`fpga_client.pack_pixels`, round-trip checked every run)
- [x] Host side of the paging protocol (`fpga_client.SobelFPGA`), tested on `SimBoard`
- [x] `reference.py`: OpenCV Sobel on the prepped 128x128 image, shown by manager.py
- [ ] `compare()` FPGA vs reference (not wanted yet)
- [x] Stage 1 hardware: paged 4096-word image memory, PAGE + ID registers
- [x] Simulation tests for stage 1 (`.venv/bin/python -m pytest examples/sobel/tests -v`)
- [x] `fpga_client.loopback()` + "FPGA readback" window in `manager.py` (checked against a fake board)
- [x] First board run (stage 1): image written, read back identical (user confirmed PASS)
- [x] Stage 2: Sobel engine (word approach) + OUT memory + CTRL/STATUS; ID 0x50BE0002
- [x] `sim_board.SimBoard` + `manager.py` local-by-default; 31 tests pass; dog.jpg 0 mismatches in sim
- [ ] Stage 2 board run (`manager.py --cloud`): FPGA Sobel matches reference.py
- [ ] Retire `sobel_sdk.py` once `fpga_client` replaces it
