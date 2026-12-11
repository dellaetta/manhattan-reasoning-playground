"""A local, simulated FPGA board: hardware/sobel_design.py in the Amaranth simulator.

`SimBoard` has the same interface as the SDK's cloud `App` (read, write,
context manager), so `fpga_client.SobelFPGA(app=SimBoard())` runs the
exact same host protocol against the real hardware description -- with
nothing sent to the cloud.

How it works: the simulator runs on a background thread. Its testbench
waits for bus requests from the host thread; while there are none it
keeps the clock ticking, so the Sobel engine runs on its own just like
real hardware does while the host polls STATUS.

Also provides `Bus`, the Wishbone handshake used by the simulation tests.
"""

import importlib.util
import queue
import threading
from pathlib import Path

from amaranth.sim import Simulator

HERE = Path(__file__).resolve().parent
DESIGN_PATH = HERE / "hardware" / "sobel_design.py"

IDLE_TICKS = 64        # clocks to advance per idle step while the host is busy


def load_design():
    """Import hardware/sobel_design.py under a unique module name."""
    spec = importlib.util.spec_from_file_location("sobel_hw_design", DESIGN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Bus:
    """Wishbone master handshake against the DUT, using *byte* addresses
    like the SDK's app.read/app.write. Matches the board's single-cycle
    registered-ack contract (same as hello_wishbone's tests)."""

    def __init__(self, ctx, dut):
        self.ctx = ctx
        self.dut = dut
        self.ticks = 0

    async def tick(self, n=1):
        await self.ctx.tick().repeat(n)
        self.ticks += n

    async def _cycle(self, byte_addr, we, dat=0):
        ctx, dut = self.ctx, self.dut
        assert byte_addr % 4 == 0, f"unaligned address {byte_addr:#x}"
        ctx.set(dut.wb_cyc, 1)
        ctx.set(dut.wb_stb, 1)
        ctx.set(dut.wb_we, we)
        ctx.set(dut.wb_adr, byte_addr >> 2)
        ctx.set(dut.wb_dat_w, dat)
        for _ in range(8):
            await self.tick()
            if ctx.get(dut.wb_ack):
                break
        else:
            raise AssertionError(f"ack never fired at {byte_addr:#05x}")
        val = ctx.get(dut.wb_dat_r)
        ctx.set(dut.wb_stb, 0)
        ctx.set(dut.wb_we, 0)
        await self.tick()
        assert ctx.get(dut.wb_ack) == 0, "ack did not clear after stb dropped"
        return val

    async def write(self, byte_addr, words, fixed_address=False):
        """Burst write: consecutive word addresses, like app.write(addr, [..])."""
        if isinstance(words, int):
            words = [words]
        for i, w in enumerate(words):
            await self._cycle(byte_addr + (0 if fixed_address else 4 * i), 1, w)

    async def read(self, byte_addr, count=1):
        vals = [await self._cycle(byte_addr + 4 * i, 0) for i in range(count)]
        return vals[0] if count == 1 else vals


class SimBoard:
    """Drop-in local replacement for the cloud `App`. Use as a context manager."""

    def __init__(self):
        self.design = load_design()
        self.dut = self.design.SobelSlave()
        self._requests: queue.Queue = queue.Queue()
        self._responses: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._bus: Bus | None = None

    # ---- lifecycle --------------------------------------------------------
    def __enter__(self) -> "SimBoard":
        sim = Simulator(self.dut)
        sim.add_clock(1 / 50e6)               # 50 MHz, like the real board
        sim.add_testbench(self._bench)
        self._thread = threading.Thread(target=sim.run, name="sim-board", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._requests.put(None)          # tell the testbench to finish
            self._thread.join()
            self._thread = None

    @property
    def cycles(self) -> int:
        """Simulated clock cycles so far (50 MHz -> 50,000 per ms)."""
        return self._bus.ticks if self._bus else 0

    # ---- App-compatible API -------------------------------------------------
    def read(self, addr: int, count: int = 1):
        return self._call("read", addr, count)

    def write(self, addr: int, value, fixed_address: bool = False) -> None:
        self._call("write", addr, value, fixed_address)

    def _call(self, *req):
        if self._thread is None:
            raise RuntimeError("SimBoard must be used inside a `with` block")
        self._requests.put(req)
        ok, result = self._responses.get()
        if not ok:
            raise result
        return result

    # ---- simulator side -----------------------------------------------------
    async def _bench(self, ctx):
        bus = self._bus = Bus(ctx, self.dut)
        ctx.set(self.dut.wb_cyc, 0)
        ctx.set(self.dut.wb_stb, 0)
        await bus.tick()
        while True:
            try:
                req = self._requests.get_nowait()
            except queue.Empty:
                await bus.tick(IDLE_TICKS)    # hardware keeps running
                continue
            if req is None:
                return
            op, *args = req
            try:
                result = await (bus.read(*args) if op == "read" else bus.write(*args))
                self._responses.put((True, result))
            except Exception as e:            # hand errors back to the host thread
                self._responses.put((False, e))
