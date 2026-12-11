"""Host-side driver for the Sobel FPGA design.

Owns everything about talking to the board: the register map, the pixel
packing format, and the page-by-page transfer protocol. The rest of the
host code only sees `SobelFPGA.run(gray) -> edges` (numpy in, numpy out).

Matches hardware/sobel_design.py stage 2 (Sobel engine). Two operations:
  run(gray)       write the image, START, wait for DONE, read the edges
  loopback(gray)  write the image and read it straight back (health check)

Backends: by default SobelFPGA talks to the CLOUD board through the SDK
(which builds + programs on the first read/write, so plain `python`
works -- no `mrg run`). Pass `app=sim_board.SimBoard()` to run the exact
same protocol against the design in the local Amaranth simulator instead.
"""

import time
from pathlib import Path

import numpy as np

import manhattan_reasoning_gym as mrg

HERE = Path(__file__).resolve().parent
# Absolute path, so it works no matter which folder you run from.
DESIGN_PATH = HERE / "hardware" / "sobel_design.py"

# ---- Image geometry (must match hardware/sobel_design.py) -----------------
WIDTH = 128
HEIGHT = 128
PIXELS_PER_WORD = 4
WORDS_PER_ROW = WIDTH // PIXELS_PER_WORD          # 32
IMAGE_WORDS = WIDTH * HEIGHT // PIXELS_PER_WORD   # 4096

# ---- Paging: the 2 KB bus window can't hold the 16 KB image ---------------
ROWS_PER_PAGE = 4
PAGE_WORDS = ROWS_PER_PAGE * WORDS_PER_ROW        # 128 words = 512 bytes
NUM_PAGES = HEIGHT // ROWS_PER_PAGE               # 32

# ---- Status/ID values (must match hardware) ---------------------------------
CTRL_START = 1 << 0
STATUS_BUSY = 1 << 0
STATUS_DONE = 1 << 1
SOBEL_ID = 0x50BE_0002   # stage 2; read from Regs.ID to confirm the right bitstream


class Regs(mrg.cloud.RegisterMap):
    """Byte addresses in the 2 KB user window (see CLAUDE.md)."""
    CTRL = 0x000        # W: bit0 START (ignored while BUSY)
    STATUS = 0x004      # R: bit0 BUSY, bit1 DONE (DONE clears on START)
    PAGE = 0x008        # RW: which 4-row page the windows below map to (0-31)
    ID = 0x00C          # R: constant SOBEL_ID
    IN_WINDOW = 0x400   # RW: 128 words, input image page PAGE
    OUT_WINDOW = 0x600  # R: 128 words, edge image page PAGE


def pack_pixels(gray: np.ndarray) -> list[int]:
    """Pack 8-bit pixels into 32-bit words, 4 per word, row-major.

    Byte order: the first pixel goes in the lowest byte (bits 7:0), the
    fourth in the highest byte (bits 31:24). The hardware must unpack in
    the same order.
    """
    flat = np.ascontiguousarray(gray, dtype=np.uint8).reshape(-1)
    assert flat.size % PIXELS_PER_WORD == 0
    words = flat.reshape(-1, PIXELS_PER_WORD).astype(np.uint32)
    packed = (
        words[:, 0]
        | (words[:, 1] << 8)
        | (words[:, 2] << 16)
        | (words[:, 3] << 24)
    )
    return [int(w) for w in packed]


def unpack_pixels(words: list[int], width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Inverse of pack_pixels: 32-bit words -> height x width uint8 image."""
    arr = np.array(words, dtype=np.uint32)
    bytes_ = np.stack([(arr >> s) & 0xFF for s in (0, 8, 16, 24)], axis=1)
    return bytes_.astype(np.uint8).reshape(height, width)


class SobelFPGA:
    """Connection to one board running the Sobel design.

    Usage:
        with SobelFPGA() as fpga:                       # cloud board
            edges = fpga.run(gray)
        with SobelFPGA(app=sim_board.SimBoard()) as fpga:   # local simulator
            edges = fpga.run(gray)

    `app` is anything with the SDK App's read/write/context-manager API.
    The cloud App is created here rather than at import time: the SDK keeps
    a global registry of every App constructed, and `mrg run` picks the
    last one, so import-time Apps cause surprises.
    """

    def __init__(self, *, app=None, check_id: bool = True, timeout_s: float = 10.0):
        self.check_id = check_id
        self.timeout_s = timeout_s
        if app is None:
            app = mrg.cloud.App("sobel", design=str(DESIGN_PATH), registers=Regs)
        self.app = app

    def __enter__(self) -> "SobelFPGA":
        self.app.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.app.__exit__(*exc)

    def loopback(self, gray: np.ndarray) -> np.ndarray:
        """Write a 128 x 128 uint8 image into FPGA memory and read it back.

        Tests the whole path (network, bus, paging, block RAM, packing)
        without any processing: the result should equal `gray` exactly.
        """
        self._check_image(gray)
        self._check_id()
        self._upload(pack_pixels(gray))
        return unpack_pixels(self._download(Regs.IN_WINDOW))

    def run(self, gray: np.ndarray) -> np.ndarray:
        """Send a 128 x 128 uint8 image, run Sobel, return the edge image."""
        self._check_image(gray)
        self._check_id()
        self._upload(pack_pixels(gray))
        self._start_and_wait()
        return unpack_pixels(self._download(Regs.OUT_WINDOW))

    @staticmethod
    def _check_image(gray: np.ndarray) -> None:
        if gray.shape != (HEIGHT, WIDTH) or gray.dtype != np.uint8:
            raise ValueError(f"expected {HEIGHT}x{WIDTH} uint8, got {gray.shape} {gray.dtype}")

    def _check_id(self) -> None:
        if not self.check_id:
            return
        got = self.app.read(Regs.ID)   # first access also builds + programs
        if got != SOBEL_ID:
            raise RuntimeError(
                f"ID register is {got:#010x}, expected {SOBEL_ID:#010x}: "
                "the board isn't running the Sobel design"
            )

    def _upload(self, words: list[int]) -> None:
        for page in range(NUM_PAGES):
            self.app.write(Regs.PAGE, page)
            self.app.write(Regs.IN_WINDOW, words[page * PAGE_WORDS:(page + 1) * PAGE_WORDS])

    def _start_and_wait(self) -> None:
        self.app.write(Regs.CTRL, CTRL_START)
        deadline = time.monotonic() + self.timeout_s
        while not (self.app.read(Regs.STATUS) & STATUS_DONE):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Sobel didn't finish within {self.timeout_s}s")

    def _download(self, window: int) -> list[int]:
        """Read the whole image, page by page, from IN_WINDOW or OUT_WINDOW."""
        words: list[int] = []
        for page in range(NUM_PAGES):
            self.app.write(Regs.PAGE, page)
            words += self.app.read(window, count=PAGE_WORDS)
        return words
