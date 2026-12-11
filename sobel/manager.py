"""Manager for the Sobel edge-detection workflow.

Directs the steps; the work lives in other modules:
  image_ops.py    OpenCV: load, prep (grayscale, 128 x 128), display
  fpga_client.py  FPGA: pixel packing, register map, host protocol
  sim_board.py    local simulated board (the real design in the Amaranth simulator)
  reference.py    OpenCV Sobel (the result the FPGA should match)

By default NOTHING is sent to the cloud: the FPGA step runs the real
hardware design (hardware/sobel_design.py) on a simulated board on this
computer, through the same fpga_client code the cloud board will use.
Only `--cloud` uses the real board (builds + programs it; no `mrg run`).

Usage (from any folder):
    python examples/sobel/manager.py               # local: simulated FPGA Sobel
    python examples/sobel/manager.py --loopback    # local: write + read back only
    python examples/sobel/manager.py --no-fpga     # skip the FPGA step entirely
    python examples/sobel/manager.py --cloud       # REAL cloud board
    python examples/sobel/manager.py --image photo.jpg --no-show
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import fpga_client
import image_ops
import reference

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "images" / "dog.jpg"


def run_fpga_step(gray: np.ndarray, *, cloud: bool, loopback: bool) -> tuple[str, np.ndarray]:
    """Run Sobel (or loopback) on the simulated or cloud board."""
    if cloud:
        where = "cloud"
        print("fpga:    CLOUD board; the first run builds + programs it "
              "(can take several minutes) ...")
        board = None                                    # SobelFPGA makes the cloud App
        timeout_s = 10.0
    else:
        import sim_board                                # needs amaranth; local only
        where = "sim"
        print("fpga:    simulated board (local, nothing sent to the cloud) ...")
        board = sim_board.SimBoard()
        timeout_s = 300.0                               # the simulator is ~1000x slower

    t0 = time.monotonic()
    with fpga_client.SobelFPGA(app=board, timeout_s=timeout_s) as fpga:
        if loopback:
            out = fpga.loopback(gray)
            title = f"FPGA readback ({where})"
        else:
            out = fpga.run(gray)
            title = f"FPGA Sobel ({where})"
    elapsed = time.monotonic() - t0

    if loopback:
        bad = int(np.count_nonzero(out != gray))
        verdict = "PASS, readback identical" if bad == 0 else f"FAIL, {bad} pixels differ"
        print(f"fpga:    loopback {verdict} ({elapsed:.1f}s)")
    else:
        print(f"fpga:    Sobel edges, {np.count_nonzero(out)} non-zero pixels "
              f"(max {out.max()}, {elapsed:.1f}s)")
    return title, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE,
                    help=f"input photo (default: images/{DEFAULT_IMAGE.name})")
    ap.add_argument("--no-show", action="store_true", help="don't open display windows")
    fpga_mode = ap.add_mutually_exclusive_group()
    fpga_mode.add_argument("--no-fpga", action="store_true", help="skip the FPGA step")
    fpga_mode.add_argument("--cloud", action="store_true",
                           help="use the REAL cloud board instead of the local simulator")
    ap.add_argument("--loopback", action="store_true",
                    help="FPGA step only writes the image and reads it back (no Sobel)")
    args = ap.parse_args()

    # 1. Prep
    original = image_ops.load_image(args.image)
    gray = image_ops.prep_for_fpga(original)
    h, w = original.shape[:2]
    print(f"input:   {args.image.name}  {w}x{h}  color")
    print(f"prepped: {gray.shape[1]}x{gray.shape[0]} grayscale "
          f"(min {gray.min()}, max {gray.max()}, mean {gray.mean():.1f})")

    # Packing must be lossless; cheap to check every run.
    words = fpga_client.pack_pixels(gray)
    assert np.array_equal(fpga_client.unpack_pixels(words), gray)
    print(f"packed:  {len(words)} 32-bit words")

    windows = {"Original": original, "Grayscale 128x128": gray}

    # 2. FPGA (simulated by default, cloud only with --cloud)
    if not args.no_fpga:
        title, out = run_fpga_step(gray, cloud=args.cloud, loopback=args.loopback)
        windows[title] = out

    # 3. OpenCV reference Sobel (on the same 128 x 128 image the FPGA gets)
    gray_before = gray.copy()
    ref_edges = reference.sobel_reference(gray)
    assert np.array_equal(gray, gray_before), "reference Sobel modified its input"
    print(f"opencv:  Sobel edges, {np.count_nonzero(ref_edges)} non-zero pixels "
          f"(max {ref_edges.max()})")
    windows["OpenCV Sobel"] = ref_edges

    # 4. Display
    if not args.no_show:
        image_ops.show(windows)

    if args.loopback and not args.no_fpga and not np.array_equal(windows[title], gray):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
