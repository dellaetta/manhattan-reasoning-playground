"""Simulation tests for hardware/sobel_design.py (stage 2: memories + Sobel engine).

No hardware or cloud needed: runs the design in the Amaranth simulator.
Run from the repo root:

    .venv/bin/python -m pytest examples/sobel/tests -v

The Sobel tests take a few seconds each (~75k simulated clocks per image).
"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest
from amaranth.sim import Simulator

SOBEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOBEL_DIR))

import fpga_client  # noqa: E402
import image_ops  # noqa: E402
import reference  # noqa: E402
import sim_board  # noqa: E402
from sim_board import Bus  # noqa: E402

design = sim_board.load_design()
W, H = design.WIDTH, design.HEIGHT


# ---- Helpers --------------------------------------------------------------------

def run_sim(test_fn):
    """Run `async test_fn(bus, dut)` against a fresh SobelSlave."""
    dut = design.SobelSlave()

    async def bench(ctx):
        ctx.set(dut.wb_cyc, 0)
        ctx.set(dut.wb_stb, 0)
        await ctx.tick()
        await test_fn(Bus(ctx, dut), dut)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(bench)
    sim.run()


def random_words(n, seed):
    rng = random.Random(seed)
    return [rng.getrandbits(32) for _ in range(n)]


async def upload(bus, words):
    for p in range(design.NUM_PAGES):
        await bus.write(design.REG_PAGE, p)
        await bus.write(design.IN_WINDOW,
                        words[p * design.PAGE_WORDS:(p + 1) * design.PAGE_WORDS])


async def download(bus, window):
    got = []
    for p in range(design.NUM_PAGES):
        await bus.write(design.REG_PAGE, p)
        got += await bus.read(window, count=design.PAGE_WORDS)
    return got


async def start_and_wait(bus, max_ticks=200_000):
    """START, then poll STATUS until DONE. Returns engine clocks taken."""
    t0 = bus.ticks
    await bus.write(design.REG_CTRL, design.CTRL_START)
    while not (await bus.read(design.REG_STATUS) & design.STATUS_DONE):
        assert bus.ticks - t0 < max_ticks, "engine never finished"
    return bus.ticks - t0


def fpga_sobel(gray):
    """Full protocol in simulation: upload, START, wait, download edges."""
    result = {}

    async def t(bus, dut):
        await upload(bus, fpga_client.pack_pixels(gray))
        result["clocks"] = await start_and_wait(bus)
        result["edges"] = fpga_client.unpack_pixels(await download(bus, design.OUT_WINDOW))

    run_sim(t)
    return result["edges"], result["clocks"]


def assert_matches_reference(gray):
    edges, _ = fpga_sobel(gray)
    ref = reference.sobel_reference(gray)
    bad = np.argwhere(edges != ref)
    assert len(bad) == 0, (
        f"{len(bad)} pixels differ; first at (row, col)={tuple(bad[0])}: "
        f"fpga {edges[tuple(bad[0])]} vs reference {ref[tuple(bad[0])]}"
    )
    return edges


# ---- Stage 1: bus, registers, paged memory -----------------------------------------

def test_constants_match_host_client():
    assert design.WIDTH == fpga_client.WIDTH
    assert design.HEIGHT == fpga_client.HEIGHT
    assert design.PIXELS_PER_WORD == fpga_client.PIXELS_PER_WORD
    assert design.IMAGE_WORDS == fpga_client.IMAGE_WORDS
    assert design.PAGE_WORDS == fpga_client.PAGE_WORDS
    assert design.NUM_PAGES == fpga_client.NUM_PAGES
    assert design.SOBEL_ID == fpga_client.SOBEL_ID
    assert design.CTRL_START == fpga_client.CTRL_START
    assert design.STATUS_BUSY == fpga_client.STATUS_BUSY
    assert design.STATUS_DONE == fpga_client.STATUS_DONE
    assert design.REG_CTRL == fpga_client.Regs.CTRL
    assert design.REG_STATUS == fpga_client.Regs.STATUS
    assert design.REG_PAGE == fpga_client.Regs.PAGE
    assert design.REG_ID == fpga_client.Regs.ID
    assert design.IN_WINDOW == fpga_client.Regs.IN_WINDOW
    assert design.OUT_WINDOW == fpga_client.Regs.OUT_WINDOW


def test_id_register():
    async def t(bus, dut):
        assert await bus.read(design.REG_ID) == design.SOBEL_ID

    run_sim(t)


def test_page_register_reads_back():
    async def t(bus, dut):
        assert await bus.read(design.REG_PAGE) == 0
        for page in (1, 17, design.NUM_PAGES - 1, 0):
            await bus.write(design.REG_PAGE, page)
            assert await bus.read(design.REG_PAGE) == page

    run_sim(t)


def test_unmapped_addresses_read_zero():
    async def t(bus, dut):
        # Put data in memory so a decode bug that aliases into it would show.
        await bus.write(design.IN_WINDOW, [0xFFFFFFFF] * 4)
        for addr in (design.REG_CTRL, 0x010, 0x200, 0x3FC):
            assert await bus.read(addr) == 0, f"{addr:#05x} should read 0"

    run_sim(t)


def test_back_to_back_register_then_memory_reads():
    """Catches read-mux timing bugs: each read must return its own data,
    not the previous access's."""
    async def t(bus, dut):
        await bus.write(design.IN_WINDOW, [0x11111111, 0x22222222])
        assert await bus.read(design.REG_ID) == design.SOBEL_ID
        assert await bus.read(design.IN_WINDOW) == 0x11111111
        assert await bus.read(design.REG_ID) == design.SOBEL_ID
        assert await bus.read(design.IN_WINDOW + 4) == 0x22222222
        assert await bus.read(design.IN_WINDOW) == 0x11111111

    run_sim(t)


def test_pages_do_not_alias():
    """Different pages hold different data; writing one leaves the others alone."""
    async def t(bus, dut):
        pages = (0, 1, 2, 16, design.NUM_PAGES - 1)
        data = {p: random_words(design.PAGE_WORDS, seed=p) for p in pages}
        for p in pages:
            await bus.write(design.REG_PAGE, p)
            await bus.write(design.IN_WINDOW, data[p])
        for p in reversed(pages):
            await bus.write(design.REG_PAGE, p)
            got = await bus.read(design.IN_WINDOW, count=design.PAGE_WORDS)
            assert got == data[p], f"page {p} came back wrong"

    run_sim(t)


def test_full_image_round_trip():
    """The whole 4096-word image, page by page, exactly as fpga_client sends it."""
    image = random_words(design.IMAGE_WORDS, seed=1234)

    async def t(bus, dut):
        await upload(bus, image)
        got = await download(bus, design.IN_WINDOW)
        bad = [i for i, (a, b) in enumerate(zip(image, got)) if a != b]
        assert not bad, f"{len(bad)} words wrong, first at word {bad[0]}"

    run_sim(t)


# ---- Stage 2: control + Sobel engine -------------------------------------------------

def test_status_starts_idle():
    async def t(bus, dut):
        assert await bus.read(design.REG_STATUS) == 0

    run_sim(t)


def test_ctrl_without_start_bit_does_nothing():
    async def t(bus, dut):
        await bus.write(design.REG_CTRL, 0)
        await bus.tick(100)
        assert await bus.read(design.REG_STATUS) == 0

    run_sim(t)


def test_start_busy_then_done():
    async def t(bus, dut):
        await bus.write(design.REG_CTRL, design.CTRL_START)
        assert await bus.read(design.REG_STATUS) == design.STATUS_BUSY
        while not (await bus.read(design.REG_STATUS) & design.STATUS_DONE):
            pass
        assert await bus.read(design.REG_STATUS) == design.STATUS_DONE   # BUSY clear

    run_sim(t)


def test_engine_takes_expected_clocks():
    """12 clocks per output word -> 49,152 per image (plus a few for polling)."""
    async def t(bus, dut):
        clocks = await start_and_wait(bus)
        assert 49_152 <= clocks < 49_152 + 50, clocks

    run_sim(t)


def test_restart_clears_done_and_gives_same_result():
    gray = np.random.default_rng(7).integers(0, 256, (H, W), dtype=np.uint8)

    async def t(bus, dut):
        await upload(bus, fpga_client.pack_pixels(gray))
        await start_and_wait(bus)
        first = await download(bus, design.OUT_WINDOW)
        await bus.write(design.REG_CTRL, design.CTRL_START)
        assert await bus.read(design.REG_STATUS) == design.STATUS_BUSY   # DONE cleared
        await start_and_wait(bus)
        assert await download(bus, design.OUT_WINDOW) == first

    run_sim(t)


def test_start_while_busy_is_ignored():
    gray = np.random.default_rng(8).integers(0, 256, (H, W), dtype=np.uint8)

    async def t(bus, dut):
        await upload(bus, fpga_client.pack_pixels(gray))
        await bus.write(design.REG_CTRL, design.CTRL_START)
        await bus.tick(1000)
        clocks = await start_and_wait(bus)       # second START, mid-run
        # Ignored: finishes when the first run does, not a full run later.
        assert clocks < 49_152 - 900, clocks
        edges = fpga_client.unpack_pixels(await download(bus, design.OUT_WINDOW))
        assert (edges == reference.sobel_reference(gray)).all()

    run_sim(t)


def _pattern(name):
    img = np.zeros((H, W), dtype=np.uint8)
    rng = np.random.default_rng(42)
    if name == "flat":
        img[:] = 100
    elif name == "vertical_step":              # strong edge -> clamps to 255
        img[:, W // 2:] = 200
    elif name == "small_vertical_step":        # weak edge -> exact, unclamped values
        img[:] = 10
        img[:, 61:] = 20
    elif name == "horizontal_step":
        img[H // 2:, :] = 200
    elif name == "single_pixel":
        img[64, 64] = 50
    elif name == "word_boundaries":            # edges right at 4-pixel word seams
        img[:, 3::8] = 30
        img[:, 4::8] = 90
    elif name == "image_edges":                # bright frame: border must still be 0
        img[:2, :] = img[-2:, :] = img[:, :2] = img[:, -2:] = 255
    elif name == "ramp":
        img[:] = (np.arange(W) * 2).astype(np.uint8)
    elif name == "checkerboard":               # max gradients -> clamping
        img[::2, ::2] = img[1::2, 1::2] = 255
    elif name == "random":
        img = rng.integers(0, 256, (H, W), dtype=np.uint8)
    return img


@pytest.mark.parametrize("name", [
    "flat", "vertical_step", "small_vertical_step", "horizontal_step",
    "single_pixel", "word_boundaries", "image_edges", "ramp", "checkerboard", "random",
])
def test_sobel_matches_reference(name):
    assert_matches_reference(_pattern(name))


def test_flat_image_gives_no_edges():
    edges, _ = fpga_sobel(_pattern("flat"))
    assert not edges.any()


def test_output_border_is_zero():
    edges = assert_matches_reference(_pattern("random"))
    assert not edges[0].any() and not edges[-1].any()
    assert not edges[:, 0].any() and not edges[:, -1].any()


def test_dog_through_real_client_on_sim_board():
    """End to end: the real fpga_client.SobelFPGA code, on the simulated board."""
    gray = image_ops.prep_for_fpga(image_ops.load_image(SOBEL_DIR / "images" / "dog.jpg"))
    with fpga_client.SobelFPGA(app=sim_board.SimBoard(), timeout_s=300) as fpga:
        assert (fpga.loopback(gray) == gray).all()
        edges = fpga.run(gray)
    ref = reference.sobel_reference(gray)
    assert np.count_nonzero(edges != ref) == 0
